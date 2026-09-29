#!/usr/bin/env python3
"""Flux Multi-User State Management — Phase 5.

Each Telegram user has isolated identity and data namespace.
No global broker account. No cross-user data leakage.
"""
import json
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List

STATE_FILE = Path(__file__).parent.parent / "models" / "user_states.json"


def _load_state() -> dict:
    """Load all user states."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def _save_state(state: dict):
    """Atomically save all user states."""
    try:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(STATE_FILE)
    except IOError as e:
        print(f"Warning: could not save user state: {e}")


def get_user_state(telegram_user_id: int) -> dict:
    """Get or create a user state."""
    state = _load_state()
    uid = str(telegram_user_id)
    
    if uid not in state:
        state[uid] = {
            "telegram_user_id": telegram_user_id,
            "telegram_chat_id": None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "last_activity": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "onboarding_complete": False,
            "onboarding_step": "start",
            "broker_connections": {},
            "selected_account": None,
            "risk_config": {
                "max_risk_per_trade": 0.01,
                "max_daily_loss": 0.03,
                "max_weekly_loss": 0.05,
                "max_exposure": 0.25,
                "max_simultaneous_positions": 3,
            },
            "preferences": {
                "language": "en",
                "notifications": True,
            },
            "conversation_state": {},
            "prediction_history": [],
            "execution_history": [],
        }
        _save_state(state)
    
    return state[uid]


def update_user_state(telegram_user_id: int, updates: dict):
    """Update specific fields in a user's state."""
    state = _load_state()
    uid = str(telegram_user_id)
    
    if uid not in state:
        state[uid] = get_user_state(telegram_user_id)
    
    for key, value in updates.items():
        state[uid][key] = value
    
    state[uid]["last_activity"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_state(state)


def get_user_by_chat_id(chat_id: int) -> Optional[dict]:
    """Find a user by their chat ID."""
    state = _load_state()
    for uid, user in state.items():
        if user.get("telegram_chat_id") == chat_id:
            return user
    return None


def add_broker_connection(
    telegram_user_id: int,
    broker: str,
    account_id: str,
    account_type: str,
    account_data: dict,
):
    """Add a broker connection for a user."""
    user = get_user_state(telegram_user_id)
    
    if "broker_connections" not in user:
        user["broker_connections"] = {}
    
    user["broker_connections"][f"{broker}:{account_id}"] = {
        "broker": broker,
        "account_id": account_id,
        "account_type": account_type,
        "account_data": account_data,
        "connected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "connected",
    }
    
    update_user_state(telegram_user_id, {"broker_connections": user["broker_connections"]})


def get_broker_accounts(telegram_user_id: int, broker: str = "deriv") -> List[dict]:
    """Get all broker accounts for a user."""
    user = get_user_state(telegram_user_id)
    accounts = []
    
    for key, conn in user.get("broker_connections", {}).items():
        if conn.get("broker") == broker:
            accounts.append(conn)
    
    return accounts


def select_account(telegram_user_id: int, account_key: str) -> bool:
    """Select the active trading account for a user."""
    user = get_user_state(telegram_user_id)
    
    if account_key not in user.get("broker_connections", {}):
        return False
    
    update_user_state(telegram_user_id, {"selected_account": account_key})
    return True


def get_selected_account(telegram_user_id: int) -> Optional[dict]:
    """Get the currently selected account for a user."""
    user = get_user_state(telegram_user_id)
    selected = user.get("selected_account")
    
    if not selected:
        return None
    
    return user.get("broker_connections", {}).get(selected)


def disconnect_broker(telegram_user_id: int, account_key: str) -> bool:
    """Disconnect a broker account."""
    user = get_user_state(telegram_user_id)
    
    if account_key not in user.get("broker_connections", {}):
        return False
    
    user["broker_connections"][account_key]["status"] = "disconnected"
    
    # Clear selection if this was selected
    if user.get("selected_account") == account_key:
        user["selected_account"] = None
    
    update_user_state(telegram_user_id, {
        "broker_connections": user["broker_connections"],
        "selected_account": user["selected_account"],
    })
    return True


def get_all_users() -> List[dict]:
    """Get all registered users."""
    state = _load_state()
    return list(state.values())


def main():
    print("=" * 60)
    print("Flux Multi-User State Management — Phase 5")
    print("=" * 60)
    
    # Test user creation
    user = get_user_state(123456789)
    print(f"\nUser created: {user['telegram_user_id']}")
    print(f"Onboarding step: {user['onboarding_step']}")
    
    # Test broker connection
    add_broker_connection(
        telegram_user_id=123456789,
        broker="deriv",
        account_id="demo_forex_1",
        account_type="DEMO",
        account_data={"balance": 10000.0, "currency": "USD", "environment": "demo"},
    )
    
    # Test account selection
    select_account(123456789, "deriv:demo_forex_1")
    
    # Verify
    user = get_user_state(123456789)
    print(f"\nBroker connections: {list(user['broker_connections'].keys())}")
    print(f"Selected account: {user['selected_account']}")
    
    # Test isolation
    user2 = get_user_state(987654321)
    print(f"\nUser 2 broker connections: {list(user2.get('broker_connections', {}).keys())}")
    print(f"User 2 selected account: {user2.get('selected_account')}")
    
    print("\nDONE")


if __name__ == "__main__":
    main()
