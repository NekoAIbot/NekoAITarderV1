#!/usr/bin/env python3
"""Flux Signal Intelligence Tests — multi-TP, lifecycle, monitoring."""
import sys
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ["TELEGRAM_BOT_TOKEN"] = "test_token"
os.environ["LLM_API_KEY"] = "test_key"

from scripts.multi_tp import generate_tp_levels, calculate_atr
from scripts.signal_lifecycle import register_signal, update_signal_status, get_signal_stats
from scripts.signal_card import format_signal_card, format_daily_report
from scripts.regime_analyzer import detect_regime
from scripts.trader_notes import get_trader_note, format_trader_note
from scripts.notification_throttle import NotificationThrottler


def test_multi_tp_long():
    """Test TP generation for LONG direction."""
    import pandas as pd
    df = pd.DataFrame({
        "open": [1.0] * 50,
        "high": [1.0 + i * 0.001 for i in range(50)],
        "low": [1.0 - 0.001 * i for i in range(50)],
        "close": [1.0 + i * 0.0005 for i in range(50)],
    })
    result = generate_tp_levels(df, "LONG", 1.025, 1.020, 0.003)
    assert len(result["tp_levels"]) >= 2
    assert all(tp > 1.025 for tp in result["tp_levels"])
    assert result["tp_levels"] == sorted(result["tp_levels"])
    print("PASS: test_multi_tp_long")


def test_multi_tp_short():
    """Test TP generation for SHORT direction."""
    import pandas as pd
    df = pd.DataFrame({
        "open": [1.0] * 50,
        "high": [1.0 + 0.001 * i for i in range(50)],
        "low": [1.0 - 0.001 * i for i in range(50)],
        "close": [1.0 - i * 0.0005 for i in range(50)],
    })
    result = generate_tp_levels(df, "SHORT", 0.975, 0.980, 0.003)
    assert len(result["tp_levels"]) >= 2
    assert all(tp < 0.975 for tp in result["tp_levels"])
    assert result["tp_levels"] == sorted(result["tp_levels"], reverse=True)
    print("PASS: test_multi_tp_short")


def test_atr_calculation():
    """Test ATR calculation."""
    import pandas as pd
    df = pd.DataFrame({
        "open": [1.0] * 20,
        "high": [1.01] * 20,
        "low": [0.99] * 20,
        "close": [1.0] * 20,
    })
    atr = calculate_atr(df)
    assert atr > 0
    print("PASS: test_atr_calculation")


def test_signal_lifecycle():
    """Test signal registration and lifecycle."""
    signal = {
        "symbol": "EURUSD",
        "direction": "LONG",
        "entry": 1.0850,
        "sl": 1.0820,
        "tp_levels": [1.0860, 1.0870, 1.0880],
        "tp_reasoning": ["TP1 — swing high", "TP2 — extension", "TP3 — ATR"],
        "model_probability": 0.82,
        "confidence": 0.82,
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "regime": "TRENDING",
        "volatility": "NORMAL",
        "structure": "BULLISH",
        "timeframe": "M15",
        "thesis": "Test thesis",
        "invalidation": "Price closes below SL",
        "atr": 0.0030,
        "r_value": 0.0030,
    }
    sid = register_signal(signal)
    assert sid is not None
    
    # Update status
    update_signal_status(sid, "QUALIFIED")
    
    # Check stats
    stats = get_signal_stats()
    assert stats["total"] >= 1
    print("PASS: test_signal_lifecycle")


def test_signal_card_format():
    """Test signal card formatting."""
    signal = {
        "signal_id": "TEST-001",
        "symbol": "EURUSD",
        "direction": "LONG",
        "entry": 1.08500,
        "stop_loss": 1.08200,
        "take_profit_1": 1.08600,
        "take_profit_2": 1.08700,
        "take_profit_3": 1.08800,
        "model_probability": 0.82,
        "regime": "TRENDING",
        "volatility": "NORMAL",
        "structure": "BULLISH",
        "signal_time": "2026-09-21T03:28:00Z",
        "status": "QUALIFIED",
        "execution_state": "not_executed",
    }
    card = format_signal_card(signal)
    assert "EURUSD" in card
    assert "LONG" in card
    assert "1.08500" in card
    assert "1.08200" in card
    assert "1.08600" in card
    assert "Confidence" in card
    assert "Risk" in card
    assert "Not executed" in card
    assert "TEST-001" in card
    assert "P=" not in card  # Should not use unexplained P= notation
    print("PASS: test_signal_card_format")


def test_tp_update_format():
    """Test TP update message formatting via signal card."""
    # TP updates are now handled through format_signal_card with tp_hits
    sig = {
        "signal_id": "TEST-TP-001",
        "symbol": "EURUSD",
        "direction": "LONG",
        "entry": 1.17455,
        "stop_loss": 1.17033,
        "take_profit_1": 1.17666,
        "model_probability": 0.76,
        "regime": "BULLISH",
        "volatility": "LOW",
        "structure": "BREAKOUT",
        "signal_time": "2026-09-21T17:30:00Z",
        "status": "TP1",
        "tp_hits": [{"tp_level": 1, "price": 1.17666, "theoretical_r": 0.5}],
        "execution_state": "not_executed",
    }
    msg = format_signal_card(sig)
    assert "EURUSD" in msg
    assert "TP1" in msg
    assert "1.17666" in msg
    assert "Not executed" in msg
    print("PASS: test_tp_update_format")


def test_regime_detection():
    """Test regime detection."""
    import pandas as pd
    df = pd.DataFrame({
        "open": [1.0] * 100,
        "high": [1.0 + i * 0.001 for i in range(100)],
        "low": [1.0 - 0.001 * i for i in range(100)],
        "close": [1.0 + i * 0.0005 for i in range(100)],
    })
    regime = detect_regime(df)
    assert "trend" in regime
    assert "volatility" in regime
    assert "structure" in regime
    assert "atr" in regime
    print("PASS: test_regime_detection")


def test_trader_notes():
    """Test trader note retrieval."""
    note = get_trader_note("high_volatility")
    assert "Volatility" in note
    
    note = get_trader_note("ranging_market")
    assert "waiting" in note.lower()
    
    note = get_trader_note(None)
    assert len(note) > 0
    print("PASS: test_trader_notes")


def test_notification_throttler():
    """Test notification throttling."""
    t = NotificationThrottler()
    key = "test_key"
    
    # First notification should pass
    assert t.can_notify(key, min_interval=1) is True
    t.record(key)
    
    # Immediate second should fail
    assert t.can_notify(key, min_interval=10) is False
    
    # After interval, should pass
    import time
    time.sleep(1.1)
    assert t.can_notify(key, min_interval=1) is True
    print("PASS: test_notification_throttler")


def test_daily_report_format():
    """Test daily report formatting."""
    report = {
        "date": "2026-09-20",
        "total_predictions": 5,
        "qualified_signals": 3,
        "rejected_signals": 2,
        "published_signals": 3,
        "resolved": 2,
        "active": 1,
        "tp1": 1, "tp2": 0, "tp3": 0, "tp4": 0, "tp5": 0,
        "sl": 0, "expired": 0,
        "total_r": 0.5, "avg_r": 0.25,
        "win_rate": 50.0, "wins": 1, "losses": 1,
    }
    msg = format_daily_report(report)
    assert "EURUSD" not in msg  # Should not contain fabricated data
    assert "5" in msg
    assert "DAILY REPORT" in msg
    print("PASS: test_daily_report_format")


def test_unsupported_symbol():
    """Test that unsupported symbols are rejected."""
    from scripts.signal_engine import SUPPORTED
    assert "BTCUSD" not in SUPPORTED
    assert "GBPJPY" not in SUPPORTED
    assert "EURUSD" in SUPPORTED
    assert "XAUUSD" in SUPPORTED
    print("PASS: test_unsupported_symbol")


def run_all_tests():
    print("=" * 60)
    print("Flux Signal Intelligence Tests")
    print("=" * 60)
    
    tests = [
        test_multi_tp_long,
        test_multi_tp_short,
        test_atr_calculation,
        test_signal_lifecycle,
        test_signal_card_format,
        test_tp_update_format,
        test_regime_detection,
        test_trader_notes,
        test_notification_throttler,
        test_daily_report_format,
        test_unsupported_symbol,
    ]
    
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1
    
    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
