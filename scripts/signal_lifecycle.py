#!/usr/bin/env python3
"""Flux Signal Lifecycle Manager — tracks signals from prediction to resolution."""
import json
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

STATE_FILE = Path(__file__).parent.parent / "models" / "signal_states.json"


def _load() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def _save(state: dict):
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_FILE)


def create_signal_id() -> str:
    return f"sig_{uuid.uuid4().hex[:12]}"


def _dedup_key(signal: dict) -> str:
    """Create a deduplication key for a signal.
    
    Uses symbol + direction + entry (rounded) to identify duplicate signals.
    Multiple legitimate predictions for the same instrument/direction/entry
    should NOT create duplicate records.
    """
    symbol = signal.get("symbol", "")
    direction = signal.get("direction", "")
    entry = signal.get("entry", 0)
    # Round entry to avoid floating point duplicates
    entry_rounded = round(entry, 5)
    return f"{symbol}:{direction}:{entry_rounded}"


def find_recent_resolved(signal: dict, state: dict, hours: int = 24) -> Optional[str]:
    """Find a recently resolved signal for the same symbol/direction/entry.
    
    Prevents the pipeline from re-creating the same signal within a time window.
    """
    symbol = signal.get("symbol", "")
    direction = signal.get("direction", "")
    entry = signal.get("entry", 0)
    entry_rounded = round(entry, 5)
    
    now = datetime.now(timezone.utc)
    
    for sid, sig in state.items():
        # Skip active signals (handled by find_duplicate_signal)
        if sig.get("status") in ("PREDICTED", "QUALIFIED", "MONITORING"):
            continue
        
        # Check if same symbol/direction/entry
        if sig.get("symbol") != symbol:
            continue
        if sig.get("direction") != direction:
            continue
        
        sig_entry = sig.get("entry", 0)
        if round(sig_entry, 5) != entry_rounded:
            continue
        
        # Check if resolved within time window
        updated_at = sig.get("updated_at", sig.get("created_at", ""))
        if updated_at:
            try:
                dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                age_hours = (now - dt).total_seconds() / 3600
                if age_hours <= hours:
                    return sid
            except Exception:
                pass
    
    return None


def find_duplicate_signal(signal: dict) -> Optional[str]:
    """Find an existing active signal that matches this one.
    
    Returns the Signal ID of the duplicate, or None.
    Only considers signals that are still active (not CLOSED/REJECTED/EXPIRED).
    """
    state = _load()
    key = _dedup_key(signal)
    for sid, existing in state.items():
        if existing.get("status") in ("CLOSED", "REJECTED", "EXPIRED"):
            continue
        if _dedup_key(existing) == key:
            return sid
    return None


def register_signal(signal: dict) -> str:
    """Register a new signal in the lifecycle.
    
    If an active duplicate exists, returns the existing Signal ID
    instead of creating a duplicate.
    
    Also checks for recently resolved signals (within 24h) to prevent
    the pipeline from re-creating the same signal after resolution.
    """
    state = _load()
    
    # Check for active duplicates
    existing_id = find_duplicate_signal(signal)
    if existing_id:
        return existing_id
    
    # Check for recently resolved signals (prevent re-creation)
    recent_id = find_recent_resolved(signal, state, hours=24)
    if recent_id:
        return recent_id
    
    sid = signal.get("signal_id") or create_signal_id()
    signal["signal_id"] = sid
    signal["status"] = "PREDICTED"
    signal["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    signal["updated_at"] = signal["created_at"]
    signal["tp_hits"] = []
    signal["theoretical_pnl"] = 0.0
    signal["theoretical_r"] = 0.0
    state[sid] = signal
    _save(state)
    return sid


def update_signal_status(signal_id: str, status: str, **kwargs):
    """Update signal status and optional fields."""
    state = _load()
    if signal_id not in state:
        return False
    state[signal_id]["status"] = status
    state[signal_id]["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for k, v in kwargs.items():
        state[signal_id][k] = v
    _save(state)
    return True


def record_tp_hit(signal_id: str, tp_level: int, price: float, 
                  theoretical_r: float):
    """Record a TP hit."""
    state = _load()
    if signal_id not in state:
        return False
    state[signal_id]["tp_hits"].append({
        "tp_level": tp_level,
        "price": price,
        "theoretical_r": theoretical_r,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    state[signal_id]["theoretical_r"] = theoretical_r
    state[signal_id]["status"] = f"TP{tp_level}"
    state[signal_id]["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _save(state)
    return True


def close_signal(signal_id: str, reason: str, theoretical_r: float = 0.0):
    """Close a signal."""
    state = _load()
    if signal_id not in state:
        return False
    state[signal_id]["status"] = "CLOSED"
    state[signal_id]["close_reason"] = reason
    state[signal_id]["theoretical_r"] = theoretical_r
    state[signal_id]["closed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state[signal_id]["updated_at"] = state[signal_id]["closed_at"]
    _save(state)
    return True


def get_active_signals() -> List[dict]:
    """Get all active (non-closed) signals."""
    state = _load()
    return [s for s in state.values() if s.get("status") not in ("CLOSED", "REJECTED", "EXPIRED")]


def get_signal(signal_id: str) -> Optional[dict]:
    """Get a signal by ID."""
    return _load().get(signal_id)


def get_all_signals() -> List[dict]:
    """Get all signals."""
    return list(_load().values())


def get_signal_stats() -> dict:
    """Get signal statistics."""
    signals = get_all_signals()
    total = len(signals)
    qualified = len([s for s in signals if s.get("status") not in ("REJECTED",)])
    resolved = len([s for s in signals if s.get("status") == "CLOSED"])
    active = len([s for s in signals if s.get("status") not in ("CLOSED", "REJECTED", "EXPIRED")])
    
    tp_hits = {}
    for s in signals:
        for hit in s.get("tp_hits", []):
            level = hit["tp_level"]
            tp_hits[level] = tp_hits.get(level, 0) + 1
    
    sl_count = len([s for s in signals if s.get("close_reason") == "SL"])
    expired = len([s for s in signals if s.get("close_reason") == "EXPIRED"])
    
    r_values = [s.get("theoretical_r", 0) for s in signals if s.get("status") == "CLOSED"]
    avg_r = sum(r_values) / len(r_values) if r_values else 0.0
    total_r = sum(r_values)
    
    return {
        "total": total,
        "qualified": qualified,
        "resolved": resolved,
        "active": active,
        "tp_hits": tp_hits,
        "sl_count": sl_count,
        "expired": expired,
        "avg_r": avg_r,
        "total_r": total_r,
    }
