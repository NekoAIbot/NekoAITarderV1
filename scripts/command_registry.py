"""Flux Telegram — Unified Command/Menu Registry.

Both slash commands and inline menu buttons resolve to the same service handlers.
"""
from typing import Callable, Dict, Any, List


# ========================= Service Registry =========================
# Each entry: command name -> handler function
# Handler signature: (user_id: int, chat_id: int, text: str) -> dict
# Returns: {"action": str, "data": dict}

SERVICE_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_service(name: str, description: str, handler: Callable):
    """Register a service in the unified registry."""
    SERVICE_REGISTRY[name] = {
        "name": name,
        "description": description,
        "handler": handler,
    }


def get_service(name: str) -> Callable:
    """Get a service handler by name."""
    entry = SERVICE_REGISTRY.get(name)
    if entry:
        return entry["handler"]
    return None


def get_command_list() -> List[dict]:
    """Get list of commands for Telegram command menu."""
    return [
        {"command": name, "description": entry["description"]}
        for name, entry in SERVICE_REGISTRY.items()
    ]


def get_inline_keyboard() -> dict:
    """Get inline keyboard with all registered services."""
    buttons = []
    for name, entry in SERVICE_REGISTRY.items():
        buttons.append([{"text": entry["description"], "callback_data": "svc:" + name}])
    return {"inline_keyboard": buttons}


def route_command(command: str, user_id: int, chat_id: int, text: str = "") -> dict:
    """Route a slash command to its service handler."""
    handler = get_service(command)
    if handler:
        return handler(user_id, chat_id, text)
    return {"action": "unknown", "data": {}}


def route_callback(callback_data: str, user_id: int, chat_id: int) -> dict:
    """Route an inline menu callback to its service handler."""
    if callback_data.startswith("svc:"):
        service_name = callback_data.split(":", 1)[1]
        handler = get_service(service_name)
        if handler:
            return handler(user_id, chat_data)
    return {"action": "unknown", "data": {}}


# ========================= Service Handlers =========================
# These are imported from telegram_bot_v2.py to avoid circular imports
# They will be registered when telegram_bot_v2.py loads

def register_all_services():
    """Register all services. Called from telegram_bot_v2.py."""
    from scripts.telegram_bot_v2 import (
        handle_accounts,
        handle_connect_broker,
        handle_review_market,
        handle_signals,
        handle_positions,
        handle_performance,
        handle_risk,
        handle_trading_updates,
        handle_settings,
        handle_help,
    )

    register_service("accounts", "💼 Accounts", handle_accounts)
    register_service("connect", "🔗 Connect Broker", handle_connect_broker)
    register_service("market", "🌐 Review Market", handle_review_market)
    register_service("signals", "📡 Signals", handle_signals)
    register_service("positions", "📊 Positions", handle_positions)
    register_service("performance", "📈 Performance", handle_performance)
    register_service("risk", "⚠️ Risk", handle_risk)
    register_service("updates", "🔔 Trading Updates", handle_trading_updates)
    register_service("settings", "⚙️ Settings", handle_settings)
    register_service("help", "❓ Help", handle_help)
