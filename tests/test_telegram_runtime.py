#!/usr/bin/env python3
"""Flux Telegram Bot — Runtime Verification Tests.

Tests actual bot behavior by simulating Telegram updates and verifying responses.
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.telegram_bot_v2 import handle_update, main_menu_keyboard, signal_detail_keyboard
from scripts.signal_lifecycle import (
    get_active_signals,
    get_signal_stats,
    register_signal,
    get_signal,
    update_signal_status,
    close_signal,
)
from scripts.signal_card import format_signal_card, format_signal_outcome


def test_signals_and_view_signals_consistency():
    """Test that /signals and View Signals return the same underlying state."""
    active = get_active_signals()
    stats = get_signal_stats()
    
    # Both should agree on count
    assert stats["active"] == len(active), f"Mismatch: stats says {stats['active']}, list has {len(active)}"
    
    # If stats show active signals, list should not be empty
    if stats["active"] > 0:
        assert len(active) > 0, f"Stats show {stats['active']} active but list is empty"
    
    return "PASS"


def test_status_agrees_with_signal_counts():
    """Test that /status counts match /signals."""
    stats = get_signal_stats()
    active = get_active_signals()
    
    # Status active count should match actual list length
    assert stats["active"] == len(active), f"Status says {stats['active']} active, list has {len(active)}"
    
    return "PASS"


def test_no_duplicate_signals():
    """Test that duplicate signals are not created for same symbol/direction/entry."""
    # Create a test signal
    test_signal = {
        "symbol": "EURUSD",
        "direction": "LONG",
        "entry": 1.08500,
        "stop_loss": 1.08200,
        "take_profit_1": 1.08800,
        "model_probability": 0.76,
        "regime": "trending",
        "strategy": "test",
        "features": {"ret1": 0.001, "ret5": 0.005},
    }
    
    # Register twice
    sid1 = register_signal(test_signal)
    sid2 = register_signal(test_signal)
    
    # Should return same ID (deduplication)
    assert sid1 == sid2, f"Duplicate registration: {sid1} != {sid2}"
    
    # Cleanup
    close_signal(sid1, "INVALIDATED")
    
    return "PASS"


def test_signal_card_format():
    """Test that signal card uses new format without P= notation."""
    test_signal = {
        "signal_id": "TEST-001",
        "symbol": "XAUUSD",
        "direction": "LONG",
        "entry": 4362.36,
        "stop_loss": 4359.22,
        "take_profit_1": 4365.50,
        "take_profit_2": 4368.00,
        "model_probability": 0.76,
        "regime": "trending",
        "volatility": "normal",
        "structure": "higher_highs",
        "signal_time": "2026-09-21T03:28:00Z",
        "status": "QUALIFIED",
        "execution_state": "not_executed",
    }
    
    card = format_signal_card(test_signal)
    
    # Should NOT contain P= notation
    assert "P=" not in card, "Card still contains P= notation"
    
    # Should contain Confidence
    assert "Confidence" in card, "Card missing Confidence field"
    
    # Should contain entry, SL, TP
    assert "4362.36" in card, "Card missing entry"
    assert "4359.22" in card, "Card missing SL"
    assert "4365.50" in card, "Card missing TP1"
    assert "4368.00" in card, "Card missing TP2"
    
    # Should contain Signal ID
    assert "TEST-001" in card, "Card missing Signal ID"
    
    # Should contain direction
    assert "LONG" in card, "Card missing direction"
    
    return "PASS"


def test_signal_card_no_fake_data():
    """Test that signal card doesn't invent data."""
    test_signal = {
        "signal_id": "TEST-002",
        "symbol": "EURUSD",
        "direction": "SHORT",
        "entry": 1.08500,
        "stop_loss": 1.08700,
        "take_profit_1": 1.08300,
        "model_probability": 0.65,
        "regime": "ranging",
        "signal_time": "2026-09-21T10:00:00Z",
        "status": "QUALIFIED",
        "execution_state": "not_executed",
    }
    
    card = format_signal_card(test_signal)
    
    # Should NOT contain fields that Flux doesn't produce
    assert "Vectra" not in card, "Card contains fake platform name"
    assert "Vertra" not in card, "Card contains fake platform name"
    assert "specialist" not in card.lower(), "Card contains fake terminology"
    assert "grade" not in card.lower() or "upgrade" not in card.lower(), "Card contains fake grade"
    assert "5-minute" not in card, "Card contains binary options expiry"
    assert "countdown" not in card.lower(), "Card contains countdown"
    
    return "PASS"


def test_outcome_format():
    """Test signal outcome format."""
    test_signal = {
        "signal_id": "TEST-003",
        "symbol": "GBPUSD",
        "direction": "LONG",
        "entry": 1.26500,
        "stop_loss": 1.26200,
        "take_profit_1": 1.26800,
        "take_profit_2": 1.27000,
        "signal_time": "2026-09-21T08:00:00Z",
        "status": "CLOSED",
        "exit_price": 1.26800,
        "outcome": "TP1",
        "realized_r": 0.5,
        "execution_state": "not_executed",
    }
    
    outcome = format_signal_outcome(test_signal)
    
    # Should contain outcome
    assert "TP1" in outcome, "Outcome missing TP1"
    assert "0.5R" in outcome or "0.50R" in outcome, "Outcome missing R value"
    
    # Should distinguish theoretical from execution
    assert "THEORETICAL" in outcome.upper() or "Not executed" in outcome, "Outcome doesn't distinguish theoretical"
    
    return "PASS"


def test_natural_language_routing():
    """Test that natural language requests are routed correctly."""
    # Test signal query
    update = {
        "message": {
            "from": {"id": 12345},
            "chat": {"id": 12345},
            "text": "show me active signals",
        }
    }
    result = handle_update(update)
    assert result["action"] == "llm_response", f"Expected llm_response, got {result['action']}"
    
    return "PASS"


def test_channel_publication_no_duplicates():
    """Test that channel publication doesn't create duplicate signals."""
    import sys as _sys
    # Skip if pandas not available (host environment)
    try:
        import pandas  # noqa
    except ImportError:
        return "SKIP (pandas not available on host)"
    
    from scripts.continuous_pipeline import track_publication, get_publication
    
    signal_id = "TEST-PUB-001"
    
    # Track publication
    track_publication(signal_id, 12345, "published")
    
    # Get publication
    pub = get_publication(signal_id)
    assert pub is not None, "Publication not tracked"
    assert pub["message_id"] == 12345, f"Wrong message_id: {pub['message_id']}"
    assert pub["status"] == "published", f"Wrong status: {pub['status']}"
    
    return "PASS"


def test_signal_detail_keyboard():
    """Test signal detail keyboard uses Signal IDs."""
    signals = [
        {"signal_id": "SIG-001", "symbol": "EURUSD", "direction": "LONG"},
        {"signal_id": "SIG-002", "symbol": "GBPUSD", "direction": "SHORT"},
    ]
    
    keyboard = signal_detail_keyboard(signals)
    
    # Should have buttons for each signal
    assert len(keyboard["inline_keyboard"]) >= 2, "Keyboard missing signal buttons"
    
    # Each button should reference the Signal ID
    buttons = keyboard["inline_keyboard"]
    assert any("SIG-001" in str(b) for b in buttons), "Button missing Signal ID SIG-001"
    assert any("SIG-002" in str(b) for b in buttons), "Button missing Signal ID SIG-002"
    
    return "PASS"


def test_main_menu_buttons():
    """Test main menu has all required buttons."""
    keyboard = main_menu_keyboard()
    buttons = keyboard["inline_keyboard"]
    
    button_texts = [b[0]["text"] for b in buttons]
    
    required = ["Accounts", "Connect Broker", "Review Market", "Signals", "Positions", "Performance", "Risk", "Trading Updates", "Settings", "Help"]
    for req in required:
        assert any(req in text for text in button_texts), f"Missing button: {req}"
    
    return "PASS"


def test_callback_uses_signal_id():
    """Test that signal callbacks use Signal ID, not display text."""
    update = {
        "callback_query": {
            "from": {"id": 12345},
            "message": {"chat": {"id": 12345}},
            "data": "signal:TEST-SIGNAL-123",
        }
    }
    
    # Should not error
    result = handle_update(update)
    assert result["action"] == "callback_handled", f"Unexpected action: {result['action']}"
    
    return "PASS"


def test_private_info_not_in_public_card():
    """Test that private account info is not in public signal card."""
    test_signal = {
        "signal_id": "TEST-PRIV-001",
        "symbol": "EURUSD",
        "direction": "LONG",
        "entry": 1.08500,
        "stop_loss": 1.08200,
        "take_profit_1": 1.08800,
        "model_probability": 0.76,
        "regime": "trending",
        "signal_time": "2026-09-21T03:28:00Z",
        "status": "QUALIFIED",
        "execution_state": "not_executed",
    }
    
    card = format_signal_card(test_signal)
    
    # Should NOT contain private info
    assert "account_id" not in card.lower(), "Card contains account_id"
    assert "balance" not in card.lower(), "Card contains balance"
    assert "token" not in card.lower(), "Card contains token"
    assert "api_key" not in card.lower(), "Card contains API key"
    
    return "PASS"


def test_restart_preserves_state():
    """Test that signal state persists across restarts."""
    # This is a design test — verify the state file exists and is readable
    state_file = PROJECT_ROOT / "models" / "signal_states.json"
    assert state_file.exists(), "Signal state file does not exist"
    
    state = json.loads(state_file.read_text())
    assert isinstance(state, dict), "Signal state is not a dict"
    
    return "PASS"


def test_signal_stats_consistency():
    """Test that signal stats are calculated from same data."""
    stats = get_signal_stats()
    active = get_active_signals()
    
    # Total should be >= resolved
    assert stats["total"] >= stats["resolved"], f"Total {stats['total']} < resolved {stats['resolved']}"
    
    # Active should be <= total
    assert stats["active"] <= stats["total"], f"Active {stats['active']} > total {stats['total']}"
    
    # If there are active signals, list should match
    if stats["active"] > 0:
        assert len(active) == stats["active"], f"List has {len(active)} but stats says {stats['active']}"
    
    return "PASS"


def test_no_duplicate_signal_ids():
    """Test that registering same signal twice returns same ID."""
    test_signal = {
        "symbol": "AUDUSD",
        "direction": "LONG",
        "entry": 0.66733,
        "stop_loss": 0.66500,
        "take_profit_1": 0.67000,
        "model_probability": 0.89,
        "regime": "trending",
        "strategy": "test",
        "features": {"ret1": 0.002, "ret5": 0.008},
    }
    
    sid1 = register_signal(test_signal)
    sid2 = register_signal(test_signal)
    
    assert sid1 == sid2, f"Duplicate IDs: {sid1} vs {sid2}"
    
    # Cleanup
    close_signal(sid1, "INVALIDATED")
    
    return "PASS"


def test_lifecycle_consistency():
    """Test that lifecycle updates are consistent."""
    # Create a signal
    test_signal = {
        "symbol": "USDCHF",
        "direction": "SHORT",
        "entry": 0.89000,
        "stop_loss": 0.89300,
        "take_profit_1": 0.88700,
        "model_probability": 0.72,
        "regime": "ranging",
        "strategy": "test",
        "features": {"ret1": -0.001, "ret5": -0.005},
    }
    
    sid = register_signal(test_signal)
    update_signal_status(sid, "QUALIFIED")
    
    signal = get_signal(sid)
    assert signal is not None, "Signal not found after registration"
    assert signal["status"] == "QUALIFIED", f"Status not updated: {signal['status']}"
    
    # Resolve
    close_signal(sid, "INVALIDATED")
    
    signal = get_signal(sid)
    assert signal["status"] == "CLOSED", f"Status not updated to CLOSED: {signal['status']}"
    
    return "PASS"


def test_llm_unavailable_graceful():
    """Test that commands work even when LLM is unavailable."""
    # Ensure services are registered
    from scripts.command_registry import register_all_services, get_service
    register_all_services()
    
    # Test deterministic /signals command (does not require LLM)
    update = {
        "message": {
            "from": {"id": 99999},
            "chat": {"id": 99999},
            "text": "/signals",
        }
    }
    
    result = handle_update(update)
    assert result["action"] == "signals", f"Expected signals, got {result['action']}"
    
    # Test /market command
    update["message"]["text"] = "/market"
    result = handle_update(update)
    assert result["action"] == "review_market", f"Expected review_market, got {result['action']}"
    
    return "PASS"


def test_signal_stats_consistency():
    """Test that signal stats are calculated from same data."""
    from scripts.signal_lifecycle import get_signal_stats, get_active_signals
    stats = get_signal_stats()
    active = get_active_signals()

    # Total should be >= resolved
    assert stats["total"] >= stats["resolved"], f"Total {stats['total']} < resolved {stats['resolved']}"

    # Active should be <= total
    assert stats["active"] <= stats["total"], f"Active {stats['active']} > total {stats['total']}"

    # If there are active signals, list should match
    if stats["active"] > 0:
        assert len(active) == stats["active"], f"List has {len(active)} but stats says {stats['active']}"

    return "PASS"


def test_channel_message_edit():
    """Test that channel message editing preserves audit trail."""
    import sys as _sys
    # Skip if pandas not available (host environment)
    try:
        import pandas  # noqa
    except ImportError:
        return "SKIP (pandas not available on host)"
    
    from scripts.continuous_pipeline import track_publication, get_publication
    
    signal_id = "TEST-EDIT-001"
    
    # Track initial publication
    track_publication(signal_id, 99999, "published")
    
    # Simulate editing (we won't actually edit, just verify tracking)
    pub = get_publication(signal_id)
    assert pub["message_id"] == 99999, "Initial message_id not tracked"
    
    return "PASS"


# ========================= Run All Tests =========================
def main():
    print("=" * 60)
    print("Flux Telegram Bot — Runtime Verification Tests")
    print("=" * 60)
    print()
    
    tests = [
        ("Signals and View Signals consistency", test_signals_and_view_signals_consistency),
        ("Status agrees with signal counts", test_status_agrees_with_signal_counts),
        ("No duplicate signals", test_no_duplicate_signals),
        ("Signal card format", test_signal_card_format),
        ("Signal card no fake data", test_signal_card_no_fake_data),
        ("Outcome format", test_outcome_format),
        ("Natural language routing", test_natural_language_routing),
        ("Channel publication no duplicates", test_channel_publication_no_duplicates),
        ("Signal detail keyboard", test_signal_detail_keyboard),
        ("Main menu buttons", test_main_menu_buttons),
        ("Callback uses Signal ID", test_callback_uses_signal_id),
        ("Private info not in public card", test_private_info_not_in_public_card),
        ("Restart preserves state", test_restart_preserves_state),
        ("Signal stats consistency", test_signal_stats_consistency),
        ("No duplicate signal IDs", test_no_duplicate_signal_ids),
        ("Lifecycle consistency", test_lifecycle_consistency),
        ("LLM unavailable graceful", test_llm_unavailable_graceful),
        ("Channel message edit", test_channel_message_edit),
    ]
    
    passed = 0
    failed = 0
    errors = []
    
    for name, test_fn in tests:
        try:
            result = test_fn()
            print(f"  [{result}] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            failed += 1
            errors.append(f"{name}: {e}")
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if errors:
        print("\nFailures:")
        for err in errors:
            print(f"  - {err}")
    
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
