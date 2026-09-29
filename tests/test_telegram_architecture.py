#!/usr/bin/env python3
"""Flux Telegram Architecture Tests — Phase 17.

Tests for onboarding, user isolation, account selection,
OAuth flow, signal display, and security.
"""
import sys
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Mock environment before imports
os.environ["TELEGRAM_BOT_TOKEN"] = "test_token"
os.environ["TELEGRAM_CHAT_ID"] = "12345"
os.environ["LLM_API_KEY"] = "test_key"

from scripts.user_state import (
    get_user_state,
    update_user_state,
    add_broker_connection,
    get_broker_accounts,
    select_account,
    get_selected_account,
    disconnect_broker,
    get_all_users,
)
from scripts.telegram_bot_v2 import (
    send_welcome,
    format_signal,
    generate_oauth_url,
    handle_oauth_callback,
    handle_update,
    main_menu_keyboard,
    market_selection_keyboard,
)
from scripts.signal_publisher import format_signal as pub_format_signal
from scripts.llm_layer import llm_chat


def test_user_creation():
    """Test that a new user is created with correct defaults."""
    user = get_user_state(999999)
    assert user["telegram_user_id"] == 999999
    assert user["onboarding_step"] == "start"
    assert user["onboarding_complete"] is False
    assert "broker_connections" in user
    assert "risk_config" in user
    print("PASS: test_user_creation")


def test_user_isolation():
    """Test that users have isolated data."""
    user1 = get_user_state(111111)
    user2 = get_user_state(222222)
    
    add_broker_connection(111111, "deriv", "acc_1", "DEMO", {"balance": 1000})
    
    accounts1 = get_broker_accounts(111111, "deriv")
    accounts2 = get_broker_accounts(222222, "deriv")
    
    assert len(accounts1) == 1
    assert len(accounts2) == 0
    print("PASS: test_user_isolation")


def test_account_selection():
    """Test account selection and switching."""
    user_id = 333333
    add_broker_connection(user_id, "deriv", "demo_forex", "DEMO", {"balance": 10000})
    add_broker_connection(user_id, "deriv", "live_forex", "LIVE", {"balance": 5000})
    
    # Select demo
    assert select_account(user_id, "deriv:demo_forex") is True
    selected = get_selected_account(user_id)
    assert selected["account_id"] == "demo_forex"
    
    # Switch to live
    assert select_account(user_id, "deriv:live_forex") is True
    selected = get_selected_account(user_id)
    assert selected["account_id"] == "live_forex"
    print("PASS: test_account_selection")


def test_disconnect():
    """Test broker disconnection."""
    user_id = 444444
    add_broker_connection(user_id, "deriv", "acc_1", "DEMO", {"balance": 1000})
    select_account(user_id, "deriv:acc_1")
    
    assert disconnect_broker(user_id, "deriv:acc_1") is True
    assert get_selected_account(user_id) is None
    print("PASS: test_disconnect")


def test_supported_markets():
    """Test that only supported markets are listed."""
    from scripts.signal_publisher import SUPPORTED_MARKETS
    expected = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]
    assert SUPPORTED_MARKETS == expected
    print("PASS: test_supported_markets")


def test_main_menu_keyboard():
    """Test main menu keyboard structure."""
    kb = main_menu_keyboard()
    assert "inline_keyboard" in kb
    assert len(kb["inline_keyboard"]) == 10  # Accounts, Connect, Market, Signals, Positions, Performance, Risk, Updates, Settings, Help
    print("PASS: test_main_menu_keyboard")


def test_market_selection_keyboard():
    """Test market selection keyboard."""
    kb = market_selection_keyboard()
    assert "inline_keyboard" in kb
    # 5 markets + back button
    assert len(kb["inline_keyboard"]) == 6
    print("PASS: test_market_selection_keyboard")


def test_format_signal():
    """Test signal formatting."""
    signal = {
        "symbol": "EURUSD",
        "direction": "LONG",
        "model_probability": 0.82,
        "entry_reference": 1.0850,
        "take_profit": 1.0875,
        "stop_loss": 1.0825,
        "r_value": 0.0035,
        "model_version": "FLUX-RF-BARRIER-v1.0",
        "status": "PAPER_TRADE",
    }
    text = format_signal(signal)
    assert "EURUSD" in text
    assert "LONG" in text
    assert "0.820" in text
    assert "FLUX-RF-BARRIER-v1.0" in text
    print("PASS: test_format_signal")


def test_oauth_url_generation():
    """Test OAuth URL generation."""
    with patch.dict(os.environ, {
        "DERIV_CLIENT_ID": "test_client",
        "DERIV_REDIRECT_URI": "https://example.com/callback",
    }):
        url = generate_oauth_url(123456)
        assert url is not None
        assert "oauth.deriv.com" in url
        assert "client_id=test_client" in url
        assert "code_challenge" in url
        assert "state=" in url
    print("PASS: test_oauth_url_generation")


def test_oauth_not_configured():
    """Test OAuth URL generation when not configured."""
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("DERIV_CLIENT_ID", None)
        os.environ.pop("DERIV_REDIRECT_URI", None)
        url = generate_oauth_url(123456)
        assert url is None
    print("PASS: test_oauth_not_configured")


def test_llm_not_configured():
    """Test LLM response when not configured."""
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("LLM_API_KEY", None)
        response = llm_chat(123456, "test")
        assert "not configured" in response.lower()
    print("PASS: test_llm_not_configured")


def test_handle_update_start():
    """Test handling /start command."""
    update = {
        "message": {
            "from": {"id": 555555},
            "chat": {"id": 11111},
            "text": "/start",
        }
    }
    with patch("scripts.telegram_bot_v2.send_message"):
        result = handle_update(update)
        assert result["action"] == "welcome_sent"
    print("PASS: test_handle_update_start")


def test_handle_update_callback():
    """Test handling callback query."""
    update = {
        "callback_query": {
            "from": {"id": 555555},
            "message": {"chat": {"id": 11111}},
            "data": "main_menu",
        }
    }
    with patch("scripts.telegram_bot_v2.send_message"):
        result = handle_update(update)
        assert result["action"] == "callback_handled"
    print("PASS: test_handle_update_callback")


def test_handle_update_natural_language():
    """Test handling natural language message."""
    update = {
        "message": {
            "from": {"id": 555555},
            "chat": {"id": 11111},
            "text": "What's happening in Gold?",
        }
    }
    with patch("scripts.telegram_bot_v2.send_message"):
        with patch("scripts.telegram_bot_v2.llm_chat", return_value="Gold is looking bullish."):
            result = handle_update(update)
            assert result["action"] == "llm_response"
    print("PASS: test_handle_update_natural_language")


def test_cross_user_isolation():
    """Test that users cannot access each other's data."""
    user1 = get_user_state(666666)
    user2 = get_user_state(777777)
    
    add_broker_connection(666666, "deriv", "private_acc", "DEMO", {"balance": 99999})
    
    # User 2 should not see user 1's accounts
    accounts2 = get_broker_accounts(777777, "deriv")
    assert len(accounts2) == 0
    print("PASS: test_cross_user_isolation")


def test_risk_config_defaults():
    """Test default risk configuration."""
    user = get_user_state(888888)
    assert user["risk_config"]["max_risk_per_trade"] == 0.01
    assert user["risk_config"]["max_daily_loss"] == 0.03
    assert user["risk_config"]["max_weekly_loss"] == 0.05
    assert user["risk_config"]["max_exposure"] == 0.25
    assert user["risk_config"]["max_simultaneous_positions"] == 3
    print("PASS: test_risk_config_defaults")


def test_all_users():
    """Test getting all users."""
    users = get_all_users()
    assert isinstance(users, list)
    assert len(users) > 0
    print("PASS: test_all_users")


def run_all_tests():
    print("=" * 60)
    print("Flux Telegram Architecture Tests — Phase 17")
    print("=" * 60)
    
    tests = [
        test_user_creation,
        test_user_isolation,
        test_account_selection,
        test_disconnect,
        test_supported_markets,
        test_main_menu_keyboard,
        test_market_selection_keyboard,
        test_format_signal,
        test_oauth_url_generation,
        test_oauth_not_configured,
        test_llm_not_configured,
        test_handle_update_start,
        test_handle_update_callback,
        test_handle_update_natural_language,
        test_cross_user_isolation,
        test_risk_config_defaults,
        test_all_users,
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
