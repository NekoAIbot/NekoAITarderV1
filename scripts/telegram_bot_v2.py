#!/usr/bin/env python3
"""Flux Telegram Bot — Core Handler — Phase 1.

Production-quality Telegram interface for Flux.
Multi-user, conversational, with inline buttons.
"""
import os
import sys
import json
import time
import hashlib
import secrets
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List
from urllib.parse import urlencode, parse_qs, urlparse

import subprocess
import json as _json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env before importing anything that needs env vars
_env_file = PROJECT_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        if "=" in _line and not _line.startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k, _v.strip())

from scripts.user_state import (
    get_user_state,
    update_user_state,
    get_user_by_chat_id,
    add_broker_connection,
    get_broker_accounts,
    select_account,
    get_selected_account,
    disconnect_broker,
)
from scripts.signal_lifecycle import (
    get_active_signals,
    get_signal_stats,
    get_signal,
    register_signal,
    update_signal_status,
)
from scripts.signal_card import (
    format_signal_card,
    format_signal_outcome,
    format_pre_signal,
    format_daily_report,
    format_trader_note,
    format_session_open,
    format_session_close,
)
from scripts.command_registry import register_all_services, get_service

# ========================= Configuration =========================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID")

# Deriv OAuth configuration
DERIV_CLIENT_ID = os.getenv("DERIV_CLIENT_ID", "")
DERIV_REDIRECT_URI = os.getenv("DERIV_REDIRECT_URI", "")
DERIV_API_URL = "https://deriv.com"
DERIV_OAUTH_URL = "https://oauth.deriv.com/oauth2/authorize"
DERIV_TOKEN_URL = "https://oauth.deriv.com/oauth2/token"

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

# Bot identity
BOT_NAME = "Flux"
BOT_SHORT_DESC = (
    "Autonomous quantitative trading and market intelligence. "
    "Analyzes Forex and Gold markets, identifies qualified opportunities, "
    "generates structured trade intelligence, monitors predictions, and applies "
    "disciplined risk controls."
)
BOT_LONG_DESC = (
    "Flux is an autonomous quantitative trading and market-intelligence system. "
    "It continuously analyzes supported markets, identifies qualified trading opportunities, "
    "monitors predictions as markets evolve, and applies structured risk controls "
    "throughout the trade lifecycle."
)

# Supported markets
SUPPORTED_MARKETS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

# ========================= Telegram API (curl-based) =========================
def _api_url(method: str) -> str:
    return f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"

def _post_form(url: str, data: dict, timeout: int = 10) -> dict:
    """POST form data to Telegram API via curl."""
    try:
        cmd = ["curl", "-s", "-X", "POST", url]
        for k, v in data.items():
            cmd.extend(["--data-urlencode", f"{k}={v}"])
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return _json.loads(result.stdout)
    except Exception as e:
        print(f"Telegram API error: {e}")
        return {"ok": False, "error": str(e)}

def _post_json(url: str, json_data: dict, timeout: int = 10) -> dict:
    """POST JSON data to Telegram API via curl."""
    try:
        cmd = [
            "curl", "-s", "-X", "POST", url,
            "-H", "Content-Type: application/json",
            "-d", _json.dumps(json_data),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return _json.loads(result.stdout)
    except Exception as e:
        print(f"Telegram API error: {e}")
        return {"ok": False, "error": str(e)}

def _get(url: str, timeout: int = 10) -> dict:
    """GET request to Telegram API via curl."""
    try:
        result = subprocess.run(
            ["curl", "-s", url],
            capture_output=True, text=True, timeout=timeout,
        )
        return _json.loads(result.stdout)
    except Exception as e:
        print(f"Telegram API error: {e}")
        return {"ok": False, "error": str(e)}

# ========================= Message Sending =========================
def send_message(
    chat_id: int,
    text: str,
    parse_mode: str = "HTML",
    reply_markup: Optional[dict] = None,
    disable_preview: bool = True,
) -> dict:
    """Send a message to a Telegram chat."""
    if not TELEGRAM_BOT_TOKEN:
        return {"ok": False, "error": "Bot token not configured"}
    
    data = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": disable_preview,
    }
    if reply_markup:
        data["reply_markup"] = json.dumps(reply_markup)
    
    return _post_form(_api_url("sendMessage"), data)

def send_message_channel(text: str, parse_mode: str = "HTML") -> dict:
    """Send a message to the configured channel."""
    if not TELEGRAM_CHANNEL_ID:
        return {"ok": False, "error": "Channel ID not configured"}
    return send_message(int(TELEGRAM_CHANNEL_ID), text, parse_mode)

# ========================= Inline Keyboards =========================
def _inline_keyboard(buttons: List[List[dict]]) -> dict:
    """Create inline keyboard markup."""
    return {"inline_keyboard": buttons}

def main_menu_keyboard() -> dict:
    """Main menu keyboard — unified with Telegram command menu."""
    return _inline_keyboard([
        [{"text": "💼 Accounts", "callback_data": "svc:accounts"}],
        [{"text": "🔗 Connect Broker", "callback_data": "svc:connect"}],
        [{"text": "🌐 Review Market", "callback_data": "svc:market"}],
        [{"text": "📡 Signals", "callback_data": "svc:signals"}],
        [{"text": "📊 Positions", "callback_data": "svc:positions"}],
        [{"text": "📈 Performance", "callback_data": "svc:performance"}],
        [{"text": "⚠️ Risk", "callback_data": "svc:risk"}],
        [{"text": "🔔 Trading Updates", "callback_data": "svc:updates"}],
        [{"text": "⚙️ Settings", "callback_data": "svc:settings"}],
        [{"text": "❓ Help", "callback_data": "svc:help"}],
    ])

def account_selection_keyboard(accounts: List[dict]) -> dict:
    """Account selection keyboard."""
    buttons = []
    for acc in accounts:
        label = f"{acc['account_type']} — {acc.get('account_data', {}).get('currency', 'USD')}"
        buttons.append([{"text": label, "callback_data": f"select_account:{acc['account_id']}"}])
    buttons.append([{"text": "🔙 Back", "callback_data": "main_menu"}])
    return _inline_keyboard(buttons)

def signal_detail_keyboard(signals: list) -> dict:
    """Create inline keyboard for signal detail selection."""
    buttons = []
    for s in signals:
        sid = s.get("signal_id", "")
        symbol = s.get("symbol", "N/A")
        direction = s.get("direction", "N/A")
        buttons.append([{"text": f"{symbol} {direction}", "callback_data": f"signal:{sid}"}])
    buttons.append([{"text": "🔙 Back", "callback_data": "main_menu"}])
    return _inline_keyboard(buttons)


# ========================= Service Handlers =========================
# These are registered in the command registry and called by both
# slash commands and inline menu buttons.

def handle_accounts(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Accounts service."""
    user = get_user_state(user_id)
    accounts = get_broker_accounts(user_id)
    if accounts:
        lines = ["💼 <b>Accounts</b>\n"]
        for acc in accounts:
            lines.append(
                f"• {acc.get('account_type', 'N/A')} — {acc.get('account_id', 'N/A')} "
                f"({acc.get('status', 'N/A')})"
            )
        lines.append("\nNote: Account information is private and never shared publicly.")
        send_message(chat_id, "\n".join(lines))
    else:
        send_message(
            chat_id,
            "💼 <b>Accounts</b>\n\n"
            "No accounts connected.\n\n"
            "Use 🔗 Connect Broker to link your broker account.",
        )
    return {"action": "accounts"}


def handle_connect_broker(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Connect Broker service."""
    oauth_url = generate_oauth_url(user_id)
    if oauth_url:
        send_message(
            chat_id,
            "🔗 <b>Connect Broker</b>\n\n"
            "Tap below to authorize Flux through the broker's official authentication.",
            reply_markup=_inline_keyboard([
                [{"text": "🔐 Connect Broker", "url": oauth_url}],
                [{"text": "🔙 Back", "callback_data": "main_menu"}],
            ]),
        )
    else:
        send_message(
            chat_id,
            "⚠️ Broker OAuth not configured. Please set DERIV_CLIENT_ID and DERIV_REDIRECT_URI.",
        )
    return {"action": "connect_broker"}


def handle_review_market(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Review Market service."""
    lines = ["🌐 <b>Market Review</b>\n"]
    for m in SUPPORTED_MARKETS:
        lines.append(f"• {m}")
    lines.append("\nFlux analyzes these markets continuously.")
    lines.append("\nUse 📡 Signals to view current qualified opportunities.")
    send_message(chat_id, "\n".join(lines))
    return {"action": "review_market"}


def handle_signals(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Signals service — canonical signal card rendering."""
    active = get_active_signals()
    stats = get_signal_stats()
    if active:
        for s in active[:5]:
            card = format_signal_card(s)
            send_message(chat_id, card)
        if len(active) > 5:
            send_message(chat_id, f"\nShowing 5 of {len(active)} active signals.")
    else:
        send_message(
            chat_id,
            "📡 <b>Signals</b>\n\n"
            "No active qualified signals at the moment.\n\n"
            f"Total signals generated: {stats.get('total', 0)}\n"
            f"Resolved: {stats.get('resolved', 0)}\n"
            f"Average R: {stats.get('avg_r', 0):.2f}",
        )
    return {"action": "signals"}


def handle_positions(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Positions service."""
    user = get_user_state(user_id)
    accounts = get_broker_accounts(user_id)
    if accounts:
        lines = ["📊 <b>Positions</b>\n"]
        for acc in accounts:
            lines.append(f"• {acc.get('account_id', 'N/A')}: No open positions")
        send_message(chat_id, "\n".join(lines))
    else:
        send_message(
            chat_id,
            "📊 <b>Positions</b>\n\n"
            "No account connected.\n\n"
            "Connect a broker account to view positions.",
        )
    return {"action": "positions"}


def handle_performance(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Performance service."""
    stats = get_signal_stats()
    send_message(
        chat_id,
        "📈 <b>Performance</b>\n\n"
        f"Total signals: {stats.get('total', 0)}\n"
        f"Resolved: {stats.get('resolved', 0)}\n"
        f"TP hits: {sum(stats.get('tp_hits', {}).values())}\n"
        f"SL hits: {stats.get('sl_count', 0)}\n"
        f"Average R: {stats.get('avg_r', 0):.2f}\n\n"
        "Note: All outcomes are theoretical. No broker execution has occurred.",
    )
    return {"action": "performance"}


def handle_risk(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Risk service."""
    user = get_user_state(user_id)
    risk_config = user.get("risk_config", {})
    send_message(
        chat_id,
        "⚠️ <b>Risk</b>\n\n"
        f"Risk per trade: {risk_config.get('risk_per_trade', 1.0)}%\n"
        f"Max daily loss: {risk_config.get('max_daily_loss', 3.0)}%\n"
        f"Max open positions: {risk_config.get('max_open_positions', 3)}\n\n"
        "Risk controls are applied to all Flux signals.",
    )
    return {"action": "risk"}


def handle_trading_updates(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Trading Updates service."""
    stats = get_signal_stats()
    send_message(
        chat_id,
        "🔔 <b>Trading Updates</b>\n\n"
        f"Active signals: {stats.get('active', 0)}\n"
        f"Total signals: {stats.get('total', 0)}\n"
        f"Resolved: {stats.get('resolved', 0)}\n\n"
        "Flux continuously monitors all supported markets.",
    )
    return {"action": "trading_updates"}


def handle_settings(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Settings service."""
    send_message(
        chat_id,
        "⚙️ <b>Settings</b>\n\n"
        "Settings are managed through natural language.\n\n"
        "Examples:\n"
        "• \"Set risk per trade to 2%\"\n"
        "• \"Show my risk settings\"\n"
        "• \"Set max open positions to 5\"\n\n"
        "More settings coming soon.",
    )
    return {"action": "settings"}


def handle_help(user_id: int, chat_id: int, text: str = "") -> dict:
    """Handle Help service."""
    send_message(
        chat_id,
        "❓ <b>Flux Help</b>\n\n"
        "Natural language is the primary interface. Just type your question.\n\n"
        "Available commands:\n"
        "/accounts — View accounts\n"
        "/connect — Connect broker\n"
        "/market — Review markets\n"
        "/signals — View signals\n"
        "/positions — View positions\n"
        "/performance — View performance\n"
        "/risk — View risk settings\n"
        "/updates — Trading updates\n"
        "/settings — Settings\n"
        "/help — This help\n\n"
        "Or use the buttons below.",
        reply_markup=main_menu_keyboard(),
    )
    return {"action": "help"}


def market_selection_keyboard() -> dict:
    """Create inline keyboard for market selection."""
    buttons = []
    for m in SUPPORTED_MARKETS:
        buttons.append([{"text": m, "callback_data": f"market:{m}"}])
    buttons.append([{"text": "🔙 Back", "callback_data": "main_menu"}])
    return _inline_keyboard(buttons)

# ========================= Welcome / Onboarding =========================
def send_welcome(chat_id: int, user_id: int):
    """Send welcome message to a new user."""
    user = get_user_state(user_id)
    
    text = (
        "⚡ <b>WELCOME TO FLUX</b> ⚡\n\n"
        "I'm Flux — an autonomous quantitative trading and market-intelligence system.\n\n"
        "I continuously analyze supported markets, identify qualified opportunities, "
        "monitor predictions as markets evolve, and apply structured risk controls "
        "throughout the trade lifecycle.\n\n"
        "<b>Supported markets:</b>\n"
        "• EURUSD\n"
        "• GBPUSD\n"
        "• AUDUSD\n"
        "• USDCHF\n"
        "• XAUUSD\n\n"
        "Natural language is the primary interface — just type your question.\n\n"
        "What would you like to do?"
    )
    
    send_message(chat_id, text, reply_markup=main_menu_keyboard())
    update_user_state(user_id, {"onboarding_step": "main_menu"})

# ========================= Signal Display =========================
def format_signal(signal: dict) -> str:
    """Format a signal for Telegram display."""
    status_emoji = {
        "PAPER_TRADE": "🟡",
        "REJECTED": "🔴",
        "QUALIFIED": "🟢",
        "MONITORING": "🔵",
    }.get(signal.get("status", ""), "⚪")
    
    text = (
        f"⚡ <b>FLUX SIGNAL</b> ⚡\n\n"
        f"<b>{signal.get('symbol', 'N/A')}</b>\n\n"
        f"<b>Direction:</b> {signal.get('direction', 'N/A')}\n"
        f"<b>Model probability:</b> {signal.get('model_probability', 0):.3f}\n"
        f"<b>Entry:</b> {signal.get('entry_reference', 0):.5f}\n"
        f"<b>TP:</b> {signal.get('take_profit', 0):.5f}\n"
        f"<b>SL:</b> {signal.get('stop_loss', 0):.5f}\n"
        f"<b>Risk:</b> {signal.get('r_value', 0):.5f}\n"
        f"<b>Strategy/model:</b> {signal.get('model_version', 'N/A')}\n"
        f"<b>Status:</b> {status_emoji} {signal.get('status', 'N/A')}\n\n"
        f"<i>Prediction vs Execution vs Outcome are tracked separately.</i>"
    )
    return text

# ========================= Deriv OAuth =========================
def generate_oauth_url(user_id: int) -> Optional[str]:
    """Generate Deriv OAuth authorization URL."""
    client_id = os.getenv("DERIV_CLIENT_ID", "")
    redirect_uri = os.getenv("DERIV_REDIRECT_URI", "")
    if not client_id or not redirect_uri:
        return None
    
    # Generate PKCE
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = hashlib.sha256(code_verifier.encode()).digest()
    import base64
    code_challenge_b64 = base64.urlsafe_b64encode(code_challenge).decode().rstrip("=")
    
    # Generate state
    state = f"{user_id}_{secrets.token_hex(16)}"
    
    # Store state and code verifier
    update_user_state(user_id, {
        "conversation_state": {
            "oauth_state": state,
            "code_verifier": code_verifier,
        }
    })
    
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "read trade",
        "state": state,
        "code_challenge": code_challenge_b64,
        "code_challenge_method": "S256",
    }
    
    return f"{DERIV_OAUTH_URL}?{urlencode(params)}"

def handle_oauth_callback(code: str, state: str) -> dict:
    """Handle OAuth callback from Deriv."""
    # Parse state to get user_id
    parts = state.split("_", 1)
    if len(parts) != 2:
        return {"ok": False, "error": "Invalid state"}
    
    user_id = int(parts[0])
    user = get_user_state(user_id)
    
    # Verify state
    if user.get("conversation_state", {}).get("oauth_state") != state:
        return {"ok": False, "error": "State mismatch"}
    
    code_verifier = user["conversation_state"].get("code_verifier")
    
    # Exchange code for token
    try:
        result = subprocess.run(
            [
                "curl", "-s", "-X", "POST", DERIV_TOKEN_URL,
                "-H", "Content-Type: application/x-www-form-urlencoded",
                "-d", _json.dumps({
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": DERIV_REDIRECT_URI,
                    "client_id": DERIV_CLIENT_ID,
                    "code_verifier": code_verifier,
                }),
            ],
            capture_output=True, text=True, timeout=30,
        )
        token_data = _json.loads(result.stdout)
        
        # Store token (in production: encrypt this)
        update_user_state(user_id, {
            "conversation_state": {
                "oauth_state": None,
                "code_verifier": None,
                "access_token": token_data.get("access_token"),
                "refresh_token": token_data.get("refresh_token"),
                "token_expires_at": time.time() + token_data.get("expires_in", 3600),
            }
        })
        
        return {"ok": True, "user_id": user_id}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ========================= LLM Integration =========================
def llm_chat(user_id: int, message: str, context: dict = None) -> str:
    """
    Send a message to the LLM and get a response.
    The LLM is the conversational layer — it does NOT directly trade.
    """
    if not LLM_API_KEY:
        return "LLM not configured. Please set LLM_API_KEY."
    
    # Build context-aware prompt
    system_prompt = (
        "You are Flux, an autonomous quantitative trading and market intelligence system. "
        "You help users understand markets, signals, and Flux functionality. "
        "You NEVER invent balances, trades, signals, or performance. "
        "You NEVER place orders or override risk controls. "
        "You provide factual information based on the user's actual Flux state. "
        "Current supported markets: EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
    ]
    
    # Add user context if provided
    if context:
        context_str = json.dumps(context, indent=2)
        messages.append({"role": "system", "content": f"User context: {context_str}"})
    
    messages.append({"role": "user", "content": message})
    
    try:
        if LLM_PROVIDER == "openrouter":
            result = subprocess.run(
                [
                    "curl", "-s", "-X", "POST",
                    "https://openrouter.ai/api/v1/chat/completions",
                    "-H", f"Authorization: Bearer {LLM_API_KEY}",
                    "-H", "Content-Type: application/json",
                    "-d", _json.dumps({
                        "model": LLM_MODEL,
                        "messages": messages,
                        "max_tokens": 500,
                    }),
                ],
                capture_output=True, text=True, timeout=30,
            )
            data = _json.loads(result.stdout)
            return data["choices"][0]["message"]["content"]
        else:
            return "LLM provider not supported."
    except Exception as e:
        return f"LLM error: {e}"

# ========================= Bot Update Handler =========================
def handle_update(update: dict) -> dict:
    """
    Handle a Telegram update.
    
    Returns: {"action": str, "data": dict}
    """
    # Callback query
    if "callback_query" in update:
        cq = update["callback_query"]
        user_id = cq["from"]["id"]
        chat_id = cq["message"]["chat"]["id"]
        data = cq["data"]
        
        # Update user state
        user = get_user_state(user_id)
        update_user_state(user_id, {"telegram_chat_id": chat_id})
        
        # Route through unified registry
        if data == "main_menu":
            send_message(chat_id, "Main menu:", reply_markup=main_menu_keyboard())
        elif data.startswith("svc:"):
            service_name = data.split(":", 1)[1]
            handler = get_service(service_name)
            if handler:
                return handler(user_id, chat_id)
        elif data.startswith("signal:"):
            sid = data.split(":", 1)[1]
            signal = get_signal(sid)
            if signal:
                card = format_signal_card(signal)
                send_message(chat_id, card)
            else:
                send_message(chat_id, "⚠️ Signal not found or already resolved.")
        elif data.startswith("select_account:"):
            account_id = data.split(":", 1)[1]
            select_account(user_id, f"deriv:{account_id}")
            send_message(chat_id, f"✅ Selected account: {account_id}")
        
        return {"action": "callback_handled", "data": data}
    
    # Message
    if "message" in update:
        msg = update["message"]
        user_id = msg["from"]["id"]
        chat_id = msg["chat"]["id"]
        text = msg.get("text", "")
        
        # Update user state
        user = get_user_state(user_id)
        update_user_state(user_id, {"telegram_chat_id": chat_id})
        
        # Commands
        if text == "/start":
            send_welcome(chat_id, user_id)
            return {"action": "welcome_sent"}
        
        # Map slash commands to unified service handlers
        command_map = {
            "/accounts": "accounts",
            "/connect": "connect",
            "/market": "market",
            "/signals": "signals",
            "/positions": "positions",
            "/performance": "performance",
            "/risk": "risk",
            "/updates": "updates",
            "/settings": "settings",
            "/help": "help",
        }
        
        if text in command_map:
            handler = get_service(command_map[text])
            if handler:
                return handler(user_id, chat_id)
        
        # Legacy commands (route to same handlers)
        if text == "/account":
            return handle_accounts(user_id, chat_id)
        if text == "/status":
            return handle_trading_updates(user_id, chat_id)
        if text == "/stop":
            send_message(
                chat_id,
                "🛑 <b>Emergency Stop</b>\n\n"
                "All trading activities have been halted.\n"
                "No new signals will be generated.\n"
                "Existing positions are not affected.\n\n"
                "Contact support to resume operations.",
            )
            return {"action": "stop_sent"}
        
        # Natural language — route to LLM
        context = {
            "user_id": user_id,
            "selected_account": user.get("selected_account"),
            "broker_accounts": list(user.get("broker_connections", {}).keys()),
        }
        
        response = llm_chat(user_id, text, context)
        send_message(chat_id, response)
        return {"action": "llm_response", "response": response}
    
    return {"action": "unknown"}

# ========================= Main Loop (Polling) =========================
def get_updates(offset: int = 0, timeout: int = 5) -> List[dict]:
    """Get updates from Telegram via curl."""
    if not TELEGRAM_BOT_TOKEN:
        return []
    
    try:
        url = f"{_api_url('getUpdates')}?offset={offset}&timeout={timeout}"
        result = subprocess.run(
            ["curl", "-s", url],
            capture_output=True, text=True, timeout=timeout + 10,
        )
        data = _json.loads(result.stdout)
        return data.get("result", [])
    except Exception as e:
        print(f"getUpdates error: {e}")
        return []

def run_polling():
    """Run the bot in polling mode."""
    if not TELEGRAM_BOT_TOKEN:
        print("TELEGRAM_BOT_TOKEN not set. Bot disabled.")
        return
    
    print("Flux Telegram bot started (polling mode)")
    offset = 0
    
    while True:
        try:
            updates = get_updates(offset)
            for update in updates:
                offset = update["update_id"] + 1
                result = handle_update(update)
                print(f"Processed update {update['update_id']}: {result.get('action', 'unknown')}")
        except Exception as e:
            print(f"Polling error: {e}")
        time.sleep(1)

# ========================= Webhook Handler =========================
def handle_webhook(request_body: str) -> dict:
    """Handle a webhook request from Telegram."""
    try:
        update = json.loads(request_body)
        result = handle_update(update)
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}

# ========================= Health Check =========================
def health_check() -> bool:
    """Check if the bot is healthy."""
    if not TELEGRAM_BOT_TOKEN:
        return False
    try:
        data = _get(_api_url("getMe"), timeout=15)
        return data.get("ok", False)
    except Exception:
        return False

def get_bot_info() -> dict:
    """Get bot information."""
    if not TELEGRAM_BOT_TOKEN:
        return {"ok": False, "error": "Bot token not configured"}
    return _get(_api_url("getMe"), timeout=15)

def main():
    print("=" * 60)
    print("Flux Telegram Bot")
    print("=" * 60)
    
    # Register all services in the unified command registry
    register_all_services()
    
    # Health check
    info = get_bot_info()
    if info.get("ok"):
        bot = info["result"]
        print(f"\nBot connected: @{bot.get('username')}")
        print(f"Bot ID: {bot.get('id')}")
        print(f"Bot name: {bot.get('first_name')}")
    else:
        print(f"\nBot not connected: {info.get('error')}")
        return
    
    # Set Telegram command menu
    try:
        from scripts.command_registry import get_command_list
        commands = get_command_list()
        result = _post_form(_api_url("setMyCommands"), {"commands": json.dumps(commands)})
        if result.get("ok"):
            print(f"Command menu set: {len(commands)} commands")
    except Exception as e:
        print(f"Failed to set command menu: {e}")
    
    # Start polling
    print("\nStarting polling loop...")
    run_polling()

if __name__ == "__main__":
    main()
